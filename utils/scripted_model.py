"""
ScriptedChatModel - a deterministic stand-in for an LLM, used ONLY for
automated tests and for the `--dry-run` mode that lets someone without an API
key check that the whole pipeline runs.

!!! It is not an LLM and produces no real design reasoning. !!!

It implements the same LangChain interfaces the agents use:
  * bind_tools(...)                -> it emits real tool calls (each bound tool once,
                                      with fixed arguments), so LangGraph executes the
                                      actual tools and returns real ToolMessages;
  * with_structured_output(Schema) -> returns a Schema instance built from the real
                                      tool outputs in the conversation (numbers copied
                                      from the tools, designs taken from a fixed list).
Designer outputs cycle through `designs` regardless of feedback, so dry-run
results must never be presented as evidence that the system improves games.
"""
from __future__ import annotations

import json
import re
from typing import Any, Optional

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableLambda
from pydantic import Field

from agents.schemas import (BalanceReport, DesignerOutput, FunReport, MetricReading, Rulebook,
                            RulesValidationReport)

TOOL_ARGS = {
    "search_design_knowledge": {"query": "reduce first player advantage and keep games interesting"},
    "search_balance_knowledge": {"query": "first player advantage compensation"},
    "search_engagement_knowledge": {"query": "comeback potential and lead changes"},
    "search_rulebook_guidance": {"query": "rulebook structure"},
}
SKIP_TOOLS = {"run_custom_matchup"}


class ScriptedChatModel(BaseChatModel):
    designs: list = Field(default_factory=list)        # RuleSets (or callables) returned by the Designer, in order
    shared: dict = Field(default_factory=lambda: {"design_idx": 0, "structured_calls": 0, "fail_next": 0,
                                                   "invalid_next": 0, "tool_calls": 0})
    bound_tools: list = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "scripted-test-model"

    # ------------------------------------------------------------ tool phase
    def bind_tools(self, tools, **kwargs):
        names = [getattr(t, "name", None) or t.get("name") for t in tools]
        return self.model_copy(update={"bound_tools": names})

    def _generate(self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs) -> ChatResult:
        called = {m.name for m in messages if isinstance(m, ToolMessage)}
        pending = [t for t in self.bound_tools if t not in called and t not in SKIP_TOOLS]
        if pending:
            name = pending[0]
            self.shared["tool_calls"] += 1
            msg = AIMessage(content="", tool_calls=[{"name": name, "args": TOOL_ARGS.get(name, {}),
                                                     "id": f"call_{self.shared['tool_calls']}", "type": "tool_call"}])
        else:
            msg = AIMessage(content="[scripted test model] I have read the tool outputs above and will now "
                                    "return the structured result.")
        return ChatResult(generations=[ChatGeneration(message=msg)])

    # ------------------------------------------------------ structured phase
    def with_structured_output(self, schema, *, include_raw: bool = False, method: str = "function_calling", **kw):
        def respond(inp):
            messages = inp if isinstance(inp, list) else inp.to_messages()
            self.shared["structured_calls"] += 1
            if self.shared.get("rate_limit_next", 0) > 0:
                self.shared["rate_limit_next"] -= 1
                raise RuntimeError("429 Resource has been exhausted (e.g. check quota).")
            if self.shared["fail_next"] > 0:
                self.shared["fail_next"] -= 1
                raise RuntimeError("simulated provider error")
            if self.shared["invalid_next"] > 0:
                self.shared["invalid_next"] -= 1
                raw = AIMessage(content="", tool_calls=[{"name": schema.__name__, "args": {"bogus": True},
                                                         "id": "call_bad", "type": "tool_call"}])
                return {"raw": raw, "parsed": None, "parsing_error": ValueError("simulated invalid structured output")}
            obj = self._build(schema, messages)
            raw = AIMessage(content="", tool_calls=[{"name": schema.__name__, "args": obj.model_dump(mode="json"),
                                                     "id": f"call_so_{self.shared['structured_calls']}",
                                                     "type": "tool_call"}])
            return {"raw": raw, "parsed": obj, "parsing_error": None} if include_raw else obj

        return RunnableLambda(respond)

    # --------------------------------------------------------------- builders
    @staticmethod
    def _tool_json(messages, name) -> Optional[dict]:
        for m in reversed(messages):
            if isinstance(m, ToolMessage) and m.name == name:
                try:
                    return json.loads(m.content)
                except json.JSONDecodeError:
                    return None
            if isinstance(m, HumanMessage) and f"`{name}`" in str(m.content):  # executed by the node
                try:
                    return json.loads(str(m.content).split(":\n", 1)[1])
                except Exception:  # noqa: BLE001
                    return None
        return None

    def _build(self, schema, messages) -> Any:
        if schema is DesignerOutput:
            i = self.shared["design_idx"]
            self.shared["design_idx"] += 1
            d = self.designs[min(i, len(self.designs) - 1)]
            rs = d() if callable(d) else d
            return DesignerOutput(ruleset=rs, changes_summary=[f"[scripted] design #{i + 1} from a fixed list"])
        if schema is RulesValidationReport:
            v = self._tool_json(messages, "validate_current_ruleset") or {}
            return RulesValidationReport(is_valid=bool(v.get("is_valid")),
                                         errors=[e["message"] for e in v.get("errors", [])],
                                         ambiguities=[w["message"] for w in v.get("warnings", [])],
                                         summary="[scripted] copied from the validation tool")
        if schema is BalanceReport:
            b = self._tool_json(messages, "get_balance_statistics") or {}
            direction = b.get("imbalance_direction", "none")
            p = b.get("primary", {})
            return BalanceReport(
                fairness_assessment={"none": "balanced", "first_player": "first_player_advantage",
                                     "second_player": "second_player_advantage", "drawish": "drawish"}[direction],
                identified_imbalance="; ".join(b.get("violations", [])) or "none",
                supporting_statistics=[f"P1 decisive share {p.get('first_player_decisive_share')}"],
                likely_cause="[scripted] no diagnosis", suggested_modifications=["[scripted] none"], confidence="low")
        if schema is FunReport:
            f = self._tool_json(messages, "compute_fun_metrics") or {}
            metrics = [MetricReading(name=k, normalized=v["normalized"]) for k, v in f.get("metrics", {}).items()]
            return FunReport(metrics=metrics, fun_score=f.get("fun_score", 0.0), weakest_aspect=f.get("weakest_aspect", ""),
                             diagnosis="[scripted] no diagnosis", supporting_evidence=[],
                             suggested_modification="[scripted] none")
        if schema is Rulebook:
            ref = (self._tool_json(messages, "get_rules_reference") or {}).get("rules_reference", "")
            title = re.search(r"Rules Reference: (.+)", ref)
            t = title.group(1) if title else "Game"
            filler = "[scripted test model - see the Rules Reference below]"
            return Rulebook(title=t, overview=filler, objective=filler, components=filler, board_setup=filler,
                            initial_positions=filler, player_setup="Player 1 moves first.", turn_sequence=filler,
                            legal_movements=filler, capture_rules=filler, special_mechanics=filler,
                            winning_conditions=filler, draw_conditions=filler, gameplay_example=filler)
        raise ValueError(f"no scripted response for {schema}")
