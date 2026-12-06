"""
Shared execution logic for the LLM agents.

Each agent run has two phases:

1. Tool phase - a LangGraph prebuilt ReAct agent (`create_react_agent`) with
   the agent's own toolset. The model decides which tools to call; LangGraph
   executes them and feeds the ToolMessages back until the model answers.
2. Structured phase - LangChain Structured Output Mode:
   `model.with_structured_output(Schema, method="function_calling", include_raw=True)`.
   Pydantic validates the result; on a parsing/validation error the agent is
   re-prompted with the exact error (up to `max_retries` times).

If a *required* tool was not called by the model, the node executes it itself
and passes the output to the model as a clearly labelled HumanMessage (it is
never disguised as an AI tool call). Every message of the run is inspected and
(optionally) printed by utils.message_inspector.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence, Type

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from pydantic import BaseModel

from utils.message_inspector import inspect_messages, print_inspection, redact


class AgentFailure(RuntimeError):
    def __init__(self, message: str, records: list[dict] | None = None):
        super().__init__(message)
        self.records = records or []


TRANSIENT_MARKERS = ("429", "resource_exhausted", "resourceexhausted", "quota", "rate limit", "ratelimit",
                     "503", "unavailable", "overloaded", "high demand", "504", "deadline", "timeout", "timed out")


TRANSIENT_EXTRA_RETRIES = 3   # extra attempts allowed for rate limits / overload / timeouts


def is_transient(exc: Exception) -> bool:
    """Rate limits, overload and timeouts: worth waiting and retrying (free API tiers hit these often)."""
    text = f"{type(exc).__name__} {exc}".lower()
    return any(m in text for m in TRANSIENT_MARKERS)


def suggested_delay(exc: Exception):
    """The wait the provider asked for, e.g. Gemini's 'Please retry in 55.6s' / retryDelay '55s'."""
    import re

    text = str(exc)
    m = re.search(r"retry in ([\d.]+)\s*(ms|s)\b", text, re.IGNORECASE)
    if m:
        value = float(m.group(1))
        return value / 1000.0 if m.group(2).lower() == "ms" else value
    m = re.search(r"retryDelay'?\"?:\s*'?\"?(\d+)s", text)
    return float(m.group(1)) if m else None


def backoff(exc: Exception, attempt: int) -> float:
    """Seconds to wait before the next attempt: the provider's own suggestion for rate limits,
    otherwise growing waits for busy/timeouts and short ones for other errors."""
    import config

    if is_transient(exc):
        hint = suggested_delay(exc)
        if hint is not None:
            return min(hint + 2.0, 120)
        return min(config.LLM_RATE_LIMIT_WAIT_S * (attempt + 1), 90)
    return min(2 ** attempt, 8) * 0.5


@dataclass
class AgentRun:
    agent: str
    output: Optional[BaseModel] = None
    messages: list[BaseMessage] = field(default_factory=list)
    records: list[dict] = field(default_factory=list)
    llm_calls: int = 0
    tools_called: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    attempts: int = 0
    seconds: float = 0.0


def run_agent(
    agent: str,
    model,
    system_prompt: str,
    task_prompt: str,
    schema: Type[BaseModel],
    iteration: int,
    tools: Sequence = (),
    required_tools: Sequence[str] = (),
    max_retries: int = 2,
    verbose: bool = True,
    recursion_limit: int = 12,
    post_validate: Optional[Callable[[BaseModel], Optional[str]]] = None,
) -> AgentRun:
    t0 = time.perf_counter()
    run = AgentRun(agent=agent)
    conv: list[BaseMessage] = [SystemMessage(content=system_prompt), HumanMessage(content=task_prompt)]
    transcript = conv.copy()
    structured_outputs = {}
    scripted = getattr(model, "_llm_type", None) == "scripted-test-model"

    def finish_inspection():
        run.records = inspect_messages(transcript, agent, iteration, structured_ids=set(structured_outputs),
                                       structured_outputs=structured_outputs, scripted=scripted)
        run.seconds = time.perf_counter() - t0
        if verbose:
            print_inspection(run.records)

    # ---------------------------------------------------------------- phase 1
    if tools:
        from langgraph.prebuilt import create_react_agent

        react = create_react_agent(model, list(tools))
        last_exc = None
        attempt = 0
        while True:
            try:
                current = conv
                observed = len(current)
                for result in react.stream({"messages": conv}, config={"recursion_limit": recursion_limit},
                                           stream_mode="values"):
                    current = result["messages"]
                    transcript.extend(current[observed:])
                    observed = len(current)
                conv = list(current)
                last_exc = None
                break
            except Exception as exc:  # noqa: BLE001 - provider/network errors, recursion limit
                last_exc = exc
                limit = max_retries + (TRANSIENT_EXTRA_RETRIES if is_transient(exc) else 0)
                run.notes.append(f"tool phase attempt {attempt + 1} failed: {type(exc).__name__}: {redact(str(exc))[:300]}")
                if attempt >= limit:
                    break
                wait = backoff(exc, attempt)
                if verbose and is_transient(exc):
                    print(f"[{agent}] provider busy / rate-limited - waiting {wait:.0f}s before retrying")
                time.sleep(wait)
                attempt += 1
        if last_exc is not None:
            finish_inspection()
            raise AgentFailure(f"{agent}: tool phase failed after retries: {redact(str(last_exc))}", run.records)
        run.llm_calls += sum(1 for m in conv if isinstance(m, AIMessage))
        run.tools_called = [m.name for m in conv if isinstance(m, ToolMessage)]
        for name in required_tools:
            if name not in run.tools_called:
                tool = next(t for t in tools if t.name == name)
                output = tool.invoke({})
                run.notes.append(f"required tool '{name}' was not called by the model; executed by the node")
                conv.append(HumanMessage(content=f"[Executed by the workflow because you did not call it] "
                                                 f"Output of tool `{name}`:\n{output}"))
                transcript.append(conv[-1])

    # ---------------------------------------------------------------- phase 2
    structured = model.with_structured_output(schema, method="function_calling", include_raw=True)
    instruction = HumanMessage(content=(
        f"Now return your final answer as a `{schema.__name__}` object. Base it strictly on the tool outputs "
        "above; do not invent numbers or unsupported mechanics."))
    attempt_msgs: list[BaseMessage] = []
    last_error = "unknown error"
    transient_used = 0
    attempt = -1
    while True:
        attempt += 1
        if attempt > max_retries + transient_used:
            break
        run.attempts = attempt + 1
        if attempt == 0:
            transcript.append(instruction)
        transcript.extend(attempt_msgs)
        try:
            res = structured.invoke(conv + [instruction] + attempt_msgs)
            run.llm_calls += 1
        except Exception as exc:  # noqa: BLE001
            last_error = f"{type(exc).__name__}: {exc}"
            run.notes.append(f"structured attempt {attempt + 1} raised {redact(last_error)[:300]}")
            if is_transient(exc):
                # a busy/rate-limited provider is not the model's fault: wait, retry the same request
                if transient_used < TRANSIENT_EXTRA_RETRIES:
                    transient_used += 1
                wait = backoff(exc, transient_used - 1)
                if verbose:
                    print(f"[{agent}] provider busy / rate-limited - waiting {wait:.0f}s before retrying")
                time.sleep(wait)
            else:
                attempt_msgs = [HumanMessage(content=f"The previous attempt failed with: {last_error[:800]}. "
                                                     f"Return a valid `{schema.__name__}`.")]
            continue
        raw, parsed, perr = res.get("raw"), res.get("parsed"), res.get("parsing_error")
        if parsed is not None and perr is None and post_validate is not None:
            perr = post_validate(parsed)
        if isinstance(raw, BaseMessage):
            transcript.append(raw)
            if isinstance(raw, AIMessage):
                structured_outputs[id(raw)] = {
                    "schema": schema.__name__,
                    "parsed": parsed.model_dump(mode="json") if isinstance(parsed, BaseModel) else parsed,
                    "error": str(perr) if perr else None,
                }
        if parsed is not None and not perr:
            run.output = parsed
            final = [instruction] + attempt_msgs + ([raw] if raw is not None else [])
            conv = conv + final
            break
        last_error = str(perr)
        run.notes.append(f"structured attempt {attempt + 1} invalid: {redact(last_error)[:300]}")
        bad = ""
        if isinstance(raw, AIMessage) and raw.tool_calls:
            bad = json.dumps(raw.tool_calls[0].get("args", {}))[:1500]
        attempt_msgs = [HumanMessage(content=(
            f"Your previous `{schema.__name__}` was rejected: {last_error[:1500]}\n"
            f"Previous output (truncated): {bad}\nReturn a corrected `{schema.__name__}`."))]
    run.messages = conv
    finish_inspection()
    if run.output is None:
        raise AgentFailure(f"{agent}: no valid {schema.__name__} after {run.attempts} attempts: {redact(last_error)[:500]}",
                           run.records)
    return run
